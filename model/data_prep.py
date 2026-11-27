"""
Step 1 & 2 - Dataset exploration and preprocessing
Dataset : Diabetes 130-US Hospitals for years 1999-2008 (UCI ML Repository, id 296)
Target  : readmitted within 30 days of discharge (1) vs. not (0)  -> binary classification

Run from the project folder:
    python model/data_prep.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_DIR / "data" / "diabetic_data.csv"
TEST_CSV = PROJECT_DIR / "test_data.csv"
RESULTS_DIR = PROJECT_DIR / "results"

SEED = 42
TEST_SIZE = 0.20
TARGET = "readmit_30d"

# Discharge disposition codes meaning the patient expired or went to hospice
# (see data/IDS_mapping.csv). These patients cannot be readmitted, so they are removed.
DISCHARGE_NO_RETURN = {11, 13, 14, 19, 20, 21}

# Columns that are identifiers, almost entirely empty, or constant
COLS_TO_DROP = [
    "encounter_id", "patient_nbr",   # identifiers, not features
    "weight",                        # ~97% missing
    "examide", "citoglipton",        # single value ("No") for every record
]

NUMERIC_FEATURES = [
    "age_years", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]

# Coded ID columns are nominal categories even though they are stored as integers
CODED_ID_FEATURES = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


def icd9_to_group(code):
    """Map an ICD-9 diagnosis code to a broad disease group (Strack et al., 2014)."""
    if pd.isna(code):
        return np.nan
    if code[0] in ("V", "E"):
        return "Other"
    value = float(code)
    if 390 <= value <= 459 or int(value) == 785:
        return "Circulatory"
    if 460 <= value <= 519 or int(value) == 786:
        return "Respiratory"
    if 520 <= value <= 579 or int(value) == 787:
        return "Digestive"
    if int(value) == 250:
        return "Diabetes"
    if 800 <= value <= 999:
        return "Injury"
    if 710 <= value <= 739:
        return "Musculoskeletal"
    if 580 <= value <= 629 or int(value) == 788:
        return "Genitourinary"
    if 140 <= value <= 239:
        return "Neoplasms"
    return "Other"


def load_raw():
    # '?' marks a missing value. The text "None" in max_glu_serum / A1Cresult means
    # "test not performed" (a real category), so pandas must not turn it into NaN.
    return pd.read_csv(RAW_CSV, na_values=["?"], keep_default_na=False, low_memory=False)


def clean(raw, verbose=True):
    """Row-level cleaning that does not learn anything from the data (no leakage)."""
    log = {"raw rows": len(raw)}
    df = raw.drop_duplicates()
    log["after removing exact duplicate rows"] = len(df)

    # Repeat encounters: keep only the first encounter of each patient so the same
    # person can never appear in both train and test sets.
    df = df.sort_values("encounter_id").drop_duplicates(subset="patient_nbr", keep="first")
    log["after keeping first encounter per patient"] = len(df)

    df = df[~df["discharge_disposition_id"].isin(DISCHARGE_NO_RETURN)]
    log["after removing expired / hospice discharges"] = len(df)

    df = df[df["gender"] != "Unknown/Invalid"]
    log["after removing invalid gender"] = len(df)

    df = df.copy()
    df[TARGET] = (df["readmitted"] == "<30").astype(int)

    # Age is given as brackets like "[70-80)" -> use the bracket midpoint (ordinal -> numeric)
    df["age_years"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5

    for col in ("diag_1", "diag_2", "diag_3"):
        df[col] = df[col].map(icd9_to_group)

    for col in CODED_ID_FEATURES:
        df[col] = df[col].astype(str)

    df = df.drop(columns=COLS_TO_DROP + ["readmitted", "age"])

    if verbose:
        for step, n in log.items():
            print(f"  {step:<48}{n:>8,}")
    return df.reset_index(drop=True)


def feature_lists(df):
    categorical = [c for c in df.columns if c not in NUMERIC_FEATURES + [TARGET]]
    return NUMERIC_FEATURES, categorical


def build_preprocessor(numeric_cols, categorical_cols, scale=True):
    """Imputation + encoding (+ optional scaling). Fitted later on the training data only."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        # Categories seen fewer than 100 times in training are merged into one
        # "infrequent" column; unseen test categories also go there.
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=100, sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric_cols),
        ("cat", Pipeline(categorical_steps), categorical_cols),
    ])


def get_train_test(verbose=False):
    df = clean(load_raw(), verbose=verbose)
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    return X_train, X_test, y_train, y_test


def plot_class_distribution(y_all, y_train, y_test):
    RESULTS_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (name, y) in zip(axes, [("Full (cleaned)", y_all), ("Train 80%", y_train), ("Test 20%", y_test)]):
        share = y.value_counts(normalize=True).sort_index() * 100
        bars = ax.bar(["Not readmitted <30d", "Readmitted <30d"], share.values, color=["#4C72B0", "#DD8452"])
        ax.bar_label(bars, fmt="%.1f%%")
        ax.set_title(f"{name}  (n={len(y):,})")
    axes[0].set_ylabel("% of records")
    fig.suptitle("Class distribution - Diabetes 130-US Hospitals")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "class_distribution.png", dpi=120)
    plt.close(fig)


def main():
    raw = load_raw()
    print(f"Raw dataset: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    missing = raw.isna().mean().mul(100).round(2)
    print("\nMissing values in raw data (%):")
    print(missing[missing > 0].sort_values(ascending=False).to_string())
    print(f"\nRepeat encounters of the same patient: {raw['patient_nbr'].duplicated().sum():,}")

    print("\nCleaning:")
    df = clean(raw)
    numeric_cols, categorical_cols = feature_lists(df)
    print(f"\nFeatures used: {len(numeric_cols) + len(categorical_cols)} "
          f"({len(numeric_cols)} numeric, {len(categorical_cols)} categorical)")
    print("  numeric    :", ", ".join(numeric_cols))
    print("  categorical:", ", ".join(categorical_cols))

    y_all = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns=TARGET), y_all, test_size=TEST_SIZE, stratify=y_all, random_state=SEED)

    print("\nClass distribution (% readmitted within 30 days):")
    for name, y in [("full", y_all), ("train", y_train), ("test", y_test)]:
        print(f"  {name:<6} n={len(y):>7,}   positive={y.mean() * 100:5.2f}%")

    prep = build_preprocessor(numeric_cols, categorical_cols)
    Xt_train = prep.fit_transform(X_train)   # fitted on training data only
    Xt_test = prep.transform(X_test)
    print(f"\nAfter encoding + scaling: train {Xt_train.shape}, test {Xt_test.shape}")

    X_test.assign(**{TARGET: y_test}).to_csv(TEST_CSV, index=False)
    print(f"Saved test split -> {TEST_CSV.name} ({len(X_test):,} rows)")
    plot_class_distribution(y_all, y_train, y_test)
    print(f"Saved chart -> results/class_distribution.png")


if __name__ == "__main__":
    main()
