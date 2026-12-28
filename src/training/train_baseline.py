
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

DATA_PATH = "data/processed/imdb"
MODEL_PATH = Path("models/saved")
RESULT_PATH = Path("reports/results")
FIGURE_PATH = Path("reports/figures")

for path in [MODEL_PATH, RESULT_PATH, FIGURE_PATH]:
    path.mkdir(parents=True, exist_ok=True)


def train_baseline():

    print("=" * 55)
    print("REVIEWMIND - TF-IDF + LOGISTIC REGRESSION")
    print("=" * 55)

    print("\nLoading processed dataset...")

    dataset = load_from_disk(DATA_PATH)

    X_train = dataset["train"]["clean_text"]
    y_train = dataset["train"]["label"]

    X_val = dataset["validation"]["clean_text"]
    y_val = dataset["validation"]["label"]

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    # Build ML pipeline.
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=100000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                strip_accents="unicode"
            )
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                solver="liblinear",
                random_state=42
            )
        )
    ])

    # Train model.
    print("\nTraining Logistic Regression...")

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print(f"Training completed in {training_time:.2f} seconds")

    # Validation predictions.
    print("\nEvaluating on validation data...")

    start_time = time.time()

    predictions = model.predict(X_val)

    prediction_time = time.time() - start_time

    # Calculate metrics.
    metrics = {
        "model": "TF-IDF + Logistic Regression",
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
        "training_time_seconds": round(training_time, 2),
        "prediction_time_seconds": round(prediction_time, 2),
        "accuracy": round(accuracy_score(y_val, predictions), 4),
        "precision": round(
            precision_score(y_val, predictions), 4
        ),
        "recall": round(
            recall_score(y_val, predictions), 4
        ),
        "f1_score": round(
            f1_score(y_val, predictions), 4
        )
    }

    print("\n" + "=" * 55)
    print("VALIDATION RESULTS")
    print("=" * 55)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            predictions,
            target_names=["Negative", "Positive"]
        )
    )

    # Confusion matrix.
    cm = confusion_matrix(y_val, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"]
    )

    display.plot(values_format="d")
    plt.title("ReviewMind - Logistic Regression")
    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "baseline_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Save trained model.
    joblib.dump(
        model,
        MODEL_PATH / "baseline_model.joblib"
    )

    # Save metrics.
    with open(
        RESULT_PATH / "baseline_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nModel saved successfully.")
    print("Metrics saved successfully.")
    print("Confusion matrix saved successfully.")

    print("\nBASELINE TRAINING COMPLETED!")


if __name__ == "__main__":
    train_baseline()
