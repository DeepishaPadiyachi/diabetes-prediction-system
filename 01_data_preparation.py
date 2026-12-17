import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# DIABETES PREDICTION - DATA PREPARATION
# ============================================================

print("=" * 70)
print("              DIABETES PREDICTION - DATA PREPARATION")
print("=" * 70)


# ============================================================
# STEP 1: LOAD DATASET
# ============================================================

print("\nSTEP 1: LOADING DATASET")
print("-" * 70)

df = pd.read_csv("Diabetes.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ============================================================
# STEP 2: DISPLAY ORIGINAL COLUMNS
# ============================================================

print("\nSTEP 2: ORIGINAL DATASET COLUMNS")
print("-" * 70)

print("Total columns:", len(df.columns))

for i, column in enumerate(df.columns, start=1):
    print(f"{i:2}. {column}")


# ============================================================
# STEP 3: DEFINE TARGET
# ============================================================

print("\nSTEP 3: SELECTING TARGET")
print("-" * 70)

target = "diagnosed_diabetes"

print("Target variable:", target)


# ============================================================
# STEP 4: REMOVE UNNECESSARY / LEAKAGE FEATURES
# ============================================================

print("\nSTEP 4: REMOVING UNNECESSARY FEATURES")
print("-" * 70)

columns_to_remove = [
    "ethnicity",
    "education_level",
    "income_level",
    "employment_status",
    "diabetes_stage",
    "diabetes_risk_score"
]

df = df.drop(columns=columns_to_remove)

print("Removed columns:")

for column in columns_to_remove:
    print("-", column)

print("\nDataset shape after removal:", df.shape)


# ============================================================
# STEP 5: SEPARATE FEATURES AND TARGET
# ============================================================

print("\nSTEP 5: SEPARATING FEATURES AND TARGET")
print("-" * 70)

X = df.drop(columns=[target])
y = df[target]

print("Number of input features:", X.shape[1])
print("Number of samples:", X.shape[0])


# ============================================================
# STEP 6: TARGET DISTRIBUTION
# ============================================================

print("\nSTEP 6: TARGET DISTRIBUTION")
print("-" * 70)

target_counts = y.value_counts()

print(target_counts)

print("\nTarget percentages:")

target_percentages = y.value_counts(normalize=True) * 100
print(target_percentages.round(2))


# ============================================================
# STEP 7: IDENTIFY FEATURE TYPES
# ============================================================

print("\nSTEP 7: IDENTIFYING FEATURE TYPES")
print("-" * 70)

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("Numerical features:", len(numerical_features))

for column in numerical_features:
    print("-", column)

print("\nCategorical features:", len(categorical_features))

for column in categorical_features:
    print("-", column)


# ============================================================
# STEP 8: CHECK MISSING VALUES
# ============================================================

print("\nSTEP 8: CHECKING MISSING VALUES")
print("-" * 70)

missing_values = df.isnull().sum()

total_missing = missing_values.sum()

if total_missing == 0:
    print("No missing values found!")
else:
    print("Missing values found:")
    print(missing_values[missing_values > 0])


# ============================================================
# STEP 9: TRAIN / TEST SPLIT
# ============================================================

print("\nSTEP 9: TRAIN / TEST SPLIT")
print("-" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train/Test split completed!")

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


# ============================================================
# STEP 10: FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("                    STEP 1 COMPLETED")
print("=" * 70)

print("\nDataset preparation summary:")
print("- Original samples :", len(df))
print("- Input features   :", X.shape[1])
print("- Training samples :", len(X_train))
print("- Testing samples  :", len(X_test))
print("- Numerical        :", len(numerical_features))
print("- Categorical      :", len(categorical_features))
print("- Missing values   :", total_missing)

print("\nTarget variable:", target)

print("\nNext step:")
print("Preprocess numerical and categorical features")
print("and train the Gradient Boosting model.")

print("=" * 70)
