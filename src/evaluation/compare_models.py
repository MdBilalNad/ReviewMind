
import json
from pathlib import Path

files = {
    "Logistic Regression": "reports/results/baseline_metrics.json",
    "LSTM Experiment 1": "reports/results/lstm_metrics.json",
    "LSTM Experiment 2": "reports/results/lstm_experiment2_metrics.json"
}

print("\n========== REVIEWMIND MODEL COMPARISON ==========\n")

results = []

for name, path in files.items():
    if Path(path).exists():
        with open(path) as f:
            data = json.load(f)

        results.append({
            "Model": name,
            "Accuracy": data["accuracy"],
            "Precision": data["precision"],
            "Recall": data["recall"],
            "F1 Score": data["f1_score"],
            "Training Time": data["training_time_seconds"]
        })

for result in results:
    print(result)

print("\n========== BEST MODEL ==========")

if results:
    best = max(results, key=lambda x: x["F1 Score"])
    print(best["Model"])
    print("F1 Score:", best["F1 Score"])
else:
    print("No experiment results found.")
import pandas as pd

df = pd.DataFrame(results)

df.to_csv(
    "reports/results/model_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")