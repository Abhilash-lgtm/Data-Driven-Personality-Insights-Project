import json
import os
import re
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
import sklearn.metrics
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# ------------------------------------
# Load data + standardize column names
# ------------------------------------
base_dir = (
    os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
)
csv_file = os.path.join(base_dir, "responses_data.csv")
df = pd.read_csv(csv_file)

# Standardize column names (trim spaces, collapse multiple spaces)
df.columns = [re.sub(r"\s+", " ", str(c).strip()) for c in df.columns]

if "ID" not in df.columns:
  df["ID"] = np.arange(len(df))

print("Dataset shape:", df.shape)

# ---------------------------
# Basic cleaning
# ---------------------------
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print("Removed duplicates:", before - len(df))

for col in ["Age", "Height", "Weight", "Number of siblings"]:
  if col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

cat_normalize_cols = [
    "Gender",
    "Education",
    "Smoking",
    "Alcohol",
    "Village - town",
    "House - block of flats",
    "Left - right handed",
    "Punctuality",
    "Lying",
    "Internet usage",
]
for col in cat_normalize_cols:
  if col in df.columns:
    df[col] = df[col].astype("string").str.strip().str.lower()

# ------------------------------------------
# Outlier checks + corrections
# ------------------------------------------
if "Height" in df.columns:
  df.loc[(df["Height"] < 120) | (df["Height"] > 230), "Height"] = np.nan
if "Weight" in df.columns:
  df.loc[(df["Weight"] < 35) | (df["Weight"] > 200), "Weight"] = np.nan
if "Age" in df.columns:
  df.loc[(df["Age"] < 14) | (df["Age"] > 60), "Age"] = np.nan


# ------------------------------------------
# Contextual replacements (Height/Weight by Gender+Age averages)
# ------------------------------------------
def fill_by_group_mean(frame, value_col, group_cols):
  if value_col not in frame.columns:
    return frame
  group_means = frame.groupby(group_cols, observed=False)[value_col].transform(
      "mean"
  )
  frame[value_col] = (
      frame[value_col].fillna(group_means).fillna(frame[value_col].mean())
  )
  return frame


if "Age" in df.columns:
  df["age_bin"] = pd.cut(
      df["Age"],
      bins=[0, 18, 24, 30, 40, 60],
      labels=["<=18", "19-24", "25-30", "31-40", "41-60"],
  )

if "Gender" in df.columns and "Age" in df.columns:
  if df["Gender"].isna().any():
    df["Gender"] = df["Gender"].fillna(df["Gender"].mode().iloc[0])
  if "Height" in df.columns:
    df = fill_by_group_mean(df, "Height", ["Gender", "age_bin"])
  if "Weight" in df.columns:
    df = fill_by_group_mean(df, "Weight", ["Gender", "age_bin"])

# ------------------------------------------
# Identify Likert-scale columns and validate bounds (1-5)
# ------------------------------------------
likert_cols = []
excluded_meta = ["ID", "Age", "Height", "Weight", "Number of siblings", "age_bin"]
for c in df.columns:
  if c in excluded_meta:
    continue
  if pd.api.types.is_numeric_dtype(df[c]):
    s = df[c].dropna()
    if len(s) > 0 and ((s >= 1) & (s <= 5)).mean() >= 0.95:
      likert_cols.append(c)

for c in likert_cols:
  df[c] = pd.to_numeric(df[c], errors="coerce").clip(1, 5)

print("Detected Likert columns:", len(likert_cols))

cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
if "age_bin" in cat_cols:
  cat_cols.remove("age_bin")

for c in cat_cols:
  if df[c].isna().any():
    df[c] = df[c].fillna(df[c].mode().iloc[0])

# KNN Impute numeric columns (excluding ID and target to avoid target leakage)
TARGET = "Happiness in life"
if TARGET not in df.columns:
  raise ValueError(f"Target column not found: {TARGET}")

# Drop rows where TARGET itself is missing so we don't train on synthetic targets
df = df.dropna(subset=[TARGET]).reset_index(drop=True)

num_cols_for_impute = [
    c
    for c in df.columns
    if pd.api.types.is_numeric_dtype(df[c]) and c not in ["ID", TARGET]
]

imputer = KNNImputer(n_neighbors=25, weights="distance")
df[num_cols_for_impute] = imputer.fit_transform(df[num_cols_for_impute])

for c in likert_cols:
  if c != TARGET:
    df[c] = np.round(df[c]).astype(int)

# ------------------------------------------
# Feature Engineering
# ------------------------------------------
cols = list(df.columns)
personality_block = [
    c
    for c in cols[76:133]
    if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and c != TARGET
]
print("Personality block size:", len(personality_block))

trait_names = [
    "Openness",
    "Conscientiousness",
    "Extraversion",
    "Agreeableness",
    "Emotional_Stability",
]

if len(personality_block) >= 10:
  scaler_traits = StandardScaler()
  Z = scaler_traits.fit_transform(df[personality_block].values)
  pca = PCA(n_components=5, random_state=42)
  traits = pca.fit_transform(Z)
  for i, name in enumerate(trait_names):
    df[name] = traits[:, i]
else:
  for name in trait_names:
    df[name] = 0.0

# Exclude TARGET from consistency metrics to prevent target leakage
feature_likert_cols = [c for c in likert_cols if c != TARGET]
df["Likert_Mean"] = df[feature_likert_cols].mean(axis=1)
df["Likert_Var"] = df[feature_likert_cols].var(axis=1)
df["Likert_Consistency"] = 1.0 / (1.0 + df["Likert_Var"])
df["Introversion_Extroversion_Index"] = df["Extraversion"]

if "Height" in df.columns and "Weight" in df.columns:
  df["BMI"] = df["Weight"] / (df["Height"] / 100.0) ** 2

# ------------------------------------------
# One-hot encode low-cardinality categoricals
# ------------------------------------------
low_card_cols = [
    c
    for c in cat_cols + (["age_bin"] if "age_bin" in df.columns else [])
    if c in df.columns and df[c].nunique(dropna=True) <= 20
]

df_model = df.copy()
if low_card_cols:
  df_model = pd.get_dummies(
      df_model, columns=low_card_cols, drop_first=True, dtype=int
  )

# ------------------------------------------
# EDA
# ------------------------------------------
print("\n--- EDA ---")
plt.figure()
df[TARGET].hist(bins=10)
plt.title("Target distribution: Happiness in life")
plt.xlabel(TARGET)
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(base_dir, "eda_target_distribution.png"))
plt.close()

num_for_corr = [
    c for c in df_model.columns if pd.api.types.is_numeric_dtype(df_model[c])
]
top_cols = (
    df_model[num_for_corr].var().sort_values(ascending=False).head(30).index.tolist()
)

plt.figure(figsize=(10, 8))
plt.imshow(df_model[top_cols].corr(), aspect="auto")
plt.xticks(range(len(top_cols)), top_cols, rotation=90, fontsize=7)
plt.yticks(range(len(top_cols)), top_cols, fontsize=7)
plt.title("Correlation heatmap (Top 30 numeric features)")
plt.colorbar()
plt.tight_layout()
plt.savefig(os.path.join(base_dir, "eda_correlation_heatmap.png"))
plt.close()

g = None
if "Gender" in df.columns:
  g = df.groupby("Gender")[trait_names].mean()
  print("\nMean trait scores by gender:")
  print(g)

# ------------------------------------------
# Clustering of participants based on trait scores
# ------------------------------------------
cluster_features = [
    c
    for c in trait_names + ["Likert_Mean", "Likert_Consistency"]
    if c in df_model.columns
]
X_cluster = df_model[cluster_features].values
scaler_cluster = StandardScaler()
X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_model["Personality_Cluster"] = kmeans.fit_predict(X_cluster_scaled)
print("\nCluster counts:")
print(df_model["Personality_Cluster"].value_counts())

# ------------------------------------------
# Regression models: predict Happiness in life
# ------------------------------------------
print("\n--- ML: Regression ---")
base_inputs = [
    c
    for c in trait_names
    + ["Age", "Height", "Weight", "BMI", "Likert_Mean", "Likert_Consistency"]
    if c in df_model.columns
]

demo_prefixes = (
    "Gender_",
    "Education_",
    "Smoking_",
    "Alcohol_",
    "Village - town_",
    "House - block of flats_",
    "age_bin_",
)
demo_cols = [c for c in df_model.columns if c.startswith(demo_prefixes)]
input_cols = list(dict.fromkeys(base_inputs + demo_cols))

X = df_model[input_cols].copy()
y = df_model[TARGET].astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = [
    ("LinearRegression", LinearRegression(), True),
    ("KNNRegressor", KNeighborsRegressor(n_neighbors=15), True),
    (
        "RandomForest",
        RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        False,
    ),
    (
        "XGBoost",
        XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        ),
        False,
    ),
]

results = []
for name, model, needs_scaled in models:
  if needs_scaled:
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
  else:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

  mae = sklearn.metrics.mean_absolute_error(y_test, pred)
  rmse = np.sqrt(sklearn.metrics.mean_squared_error(y_test, pred))
  r2 = sklearn.metrics.r2_score(y_test, pred)
  results.append([name, mae, rmse, r2])

