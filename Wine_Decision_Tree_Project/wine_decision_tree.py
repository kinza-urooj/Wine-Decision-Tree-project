"""
Wine Classification - Decision Tree ML Project
Dataset: scikit-learn built-in Wine dataset (178 rows, 13 features, 3 classes)
Run: py wine_decision_tree.py
"""

from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

for folder in (DATA_DIR, OUTPUT_DIR, MODEL_DIR):
    folder.mkdir(exist_ok=True)

def main():
    print("=" * 60)
    print("WINE CLASSIFICATION - DECISION TREE PROJECT")
    print("=" * 60)

    # 1. Load dataset
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    df["target_name"] = df["target"].map(
        {i: name for i, name in enumerate(wine.target_names)}
    )
    print(f"\nOriginal dataset shape: {df.shape}")
    df.to_csv(DATA_DIR / "wine_original.csv", index=False)

    # 2. Clean dataset
    df = df.drop_duplicates().copy()
    feature_cols = list(wine.feature_names)
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype(int)
    df["target_name"] = df["target"].map(
        {i: name for i, name in enumerate(wine.target_names)}
    )
    df.to_csv(DATA_DIR / "wine_cleaned.csv", index=False)

    print(f"Cleaned dataset shape: {df.shape}")
    print(f"Duplicate rows remaining: {df.duplicated().sum()}")
    print(f"Missing values by column:\n{df.isnull().sum()}")

    # 3. EDA
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="target_name")
    plt.title("Wine Class Distribution")
    plt.xlabel("Wine class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    df[feature_cols].hist(figsize=(14, 10), bins=18)
    plt.suptitle("Wine Feature Distributions")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_histograms.png", dpi=150)
    plt.close()

    plt.figure(figsize=(13, 10))
    sns.heatmap(df[feature_cols].corr(), cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # 4. Split data
    X = df[feature_cols]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 5. Train Decision Tree (imputer is fitted only on training data)
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("decision_tree", DecisionTreeClassifier(
            criterion="gini", max_depth=4, random_state=42
        ))
    ])
    pipeline.fit(X_train, y_train)

    # 6. Predictions and evaluation
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, target_names=wine.target_names,
        output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_test, predictions, target_names=wine.target_names,
        zero_division=0
    )

    prediction_output = X_test.copy()
    prediction_output["actual_class"] = y_test.map(
        {i: name for i, name in enumerate(wine.target_names)}
    )
    prediction_output["predicted_class"] = pd.Series(
        predictions, index=X_test.index
    ).map({i: name for i, name in enumerate(wine.target_names)})
    prediction_output.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=wine.target_names, yticklabels=wine.target_names
    )
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title("Decision Tree Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    plt.figure(figsize=(20, 10))
    plot_tree(
        pipeline.named_steps["decision_tree"],
        feature_names=feature_cols,
        class_names=list(wine.target_names),
        filled=True, rounded=True, fontsize=8
    )
    plt.title("Trained Decision Tree")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_tree.png", dpi=150)
    plt.close()

    with open(OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {accuracy:.4f}\n\n")
        f.write(report_text)

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"accuracy": accuracy, "classification_report": report}, f, indent=2)

    # 7. Save complete pipeline
    joblib.dump(pipeline, MODEL_DIR / "wine_decision_tree_pipeline.joblib")

    print("\nModel: Decision Tree Classifier")
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification report:\n")
    print(report_text)
    print("\nFinished! Check data/, outputs/, and models/.")

if __name__ == "__main__":
    main()
