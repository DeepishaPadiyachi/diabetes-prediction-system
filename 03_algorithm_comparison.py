import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("Diabetes.csv")

print("=" * 70)
print("DIABETES PREDICTION - ALGORITHM COMPARISON")
print("=" * 70)

print("\nDataset shape:", df.shape)


# ============================================================
# REMOVE UNUSED FEATURES
# ============================================================

columns_to_remove = [
    "ethnicity",
    "education_level",
    "income_level",
    "employment_status",
    "diabetes_stage",
    "diabetes_risk_score"
]

df = df.drop(columns=columns_to_remove)

print("Features used:", df.shape[1] - 1)


# ============================================================
# SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["diagnosed_diabetes"])
y = df["diagnosed_diabetes"]


# ============================================================
# IDENTIFY FEATURE TYPES
# ============================================================

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


# ============================================================
# PREPROCESSING
# ============================================================

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# ALGORITHMS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}


# ============================================================
# TRAIN AND EVALUATE
# ============================================================

results = []

confusion_matrices = {}

trained_models = {}


for name, model in models.items():

    print("\n" + "-" * 70)
    print("Training:", name)
    print("-" * 70)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_probability = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    confusion_matrices[name] = cm
    trained_models[name] = pipeline

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")


# ============================================================
# COMPARISON TABLE
# ============================================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 90)
print("ALGORITHM COMPARISON")
print("=" * 90)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1 Score": "{:.4f}".format,
            "ROC-AUC": "{:.4f}".format
        }
    )
)


# ============================================================
# FIND BEST MODEL
# ============================================================

best_index = results_df["F1 Score"].idxmax()

best_model_name = results_df.loc[
    best_index,
    "Algorithm"
]

print("\n" + "=" * 70)
print("BEST MODEL")
print("=" * 70)

print("Selected model:", best_model_name)

print(
    "Reason: Highest F1 Score among the tested algorithms."
)


# ============================================================
# SAVE COMPARISON RESULTS
# ============================================================

results_df.to_csv(
    "algorithm_comparison_results.csv",
    index=False
)

print("\nComparison results saved as:")
print("algorithm_comparison_results.csv")


# ============================================================
# CREATE COMPARISON GRAPH
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

ax = results_df.set_index(
    "Algorithm"
)[metrics].plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Diabetes Prediction - Algorithm Comparison")
plt.ylabel("Score")
plt.xlabel("Algorithm")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    "algorithm_comparison.png",
    dpi=300
)

plt.close()

print("Comparison graph saved as:")
print("algorithm_comparison.png")


# ============================================================
# CREATE CONFUSION MATRIX IMAGE
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 10)
)

axes = axes.ravel()

for index, (name, cm) in enumerate(
    confusion_matrices.items()
):

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Diabetes", "Diabetes"]
    )

    display.plot(
        ax=axes[index],
        values_format="d",
        colorbar=False
    )

    axes[index].set_title(
        name
    )


plt.suptitle(
    "Confusion Matrix Comparison",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrix image saved as:")
print("confusion_matrix_comparison.png")


# ============================================================
# SAVE BEST MODEL
# ============================================================

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    "best_diabetes_model.pkl"
)

print("\nBest model saved as:")
print("best_diabetes_model.pkl")


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("ALGORITHM COMPARISON COMPLETE")
print("=" * 70)

print("\nGenerated files:")
print("- algorithm_comparison_results.csv")
print("- algorithm_comparison.png")
print("- confusion_matrix_comparison.png")
print("- best_diabetes_model.pkl")

print("\nDone.")
