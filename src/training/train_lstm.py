
import json
import re
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_from_disk
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset

# Configuration
DATA_PATH = "data/processed/imdb"
MODEL_PATH = Path("models/saved")
RESULT_PATH = Path("reports/results")
FIGURE_PATH = Path("reports/figures")

VOCAB_SIZE = 15000
MAX_LENGTH = 250
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
BATCH_SIZE = 128
EPOCHS = 5
TRAIN_LIMIT = 8000

PAD_TOKEN = 0
UNK_TOKEN = 1

torch.set_num_threads(2)
torch.manual_seed(42)
np.random.seed(42)

for path in [MODEL_PATH, RESULT_PATH, FIGURE_PATH]:
    path.mkdir(parents=True, exist_ok=True)


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def build_vocabulary(texts):
    counter = Counter()

    for text in texts:
        counter.update(tokenize(text))

    vocabulary = {
        "<PAD>": PAD_TOKEN,
        "<UNK>": UNK_TOKEN
    }

    for word, _ in counter.most_common(VOCAB_SIZE - 2):
        vocabulary[word] = len(vocabulary)

    return vocabulary


def encode_text(text, vocabulary):
    tokens = tokenize(text)[:MAX_LENGTH]

    ids = [
        vocabulary.get(token, UNK_TOKEN)
        for token in tokens
    ]

    length = max(len(ids), 1)

    ids += [PAD_TOKEN] * (MAX_LENGTH - len(ids))

    return ids, length


class ReviewDataset(Dataset):

    def __init__(self, texts, labels, vocabulary):
        encoded = [
            encode_text(text, vocabulary)
            for text in texts
        ]

        self.texts = torch.tensor(
            [item[0] for item in encoded],
            dtype=torch.long
        )

        self.lengths = torch.tensor(
            [item[1] for item in encoded],
            dtype=torch.long
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            self.texts[index],
            self.lengths[index],
            self.labels[index]
        )


class LSTMClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIM,
            padding_idx=PAD_TOKEN
        )

        self.lstm = nn.LSTM(
            input_size=EMBEDDING_DIM,
            hidden_size=HIDDEN_DIM,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(HIDDEN_DIM, 1)

    def forward(self, x, lengths):

        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        output = self.dropout(hidden[-1])

        return self.fc(output).squeeze(1)


def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    predictions = []
    actual_labels = []

    start_time = time.time()

    with torch.no_grad():

        for inputs, lengths, labels in loader:

            outputs = model(inputs, lengths)

            loss = criterion(outputs, labels)
            total_loss += loss.item()

            predicted = (
                torch.sigmoid(outputs) >= 0.5
            ).int()

            predictions.extend(predicted.numpy())
            actual_labels.extend(labels.numpy())

    prediction_time = time.time() - start_time

    average_loss = total_loss / len(loader)

    return (
        average_loss,
        predictions,
        actual_labels,
        prediction_time
    )


def train():

    print("=" * 55)
    print("REVIEWMIND - LSTM EXPERIMENT 2")
    print("=" * 55)

    print("\nLoading dataset...")

    dataset = load_from_disk(DATA_PATH)

    train_df = dataset["train"].to_pandas()

    # Reproducible, balanced training subset.
    train_df = (
        train_df.groupby("label", group_keys=False)
        .sample(
            n=TRAIN_LIMIT // 2,
            random_state=42
        )
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    train_texts = train_df["clean_text"].tolist()
    train_labels = train_df["label"].tolist()

    val_texts = dataset["validation"]["clean_text"]
    val_labels = dataset["validation"]["label"]

    print("Training samples:", len(train_texts))
    print("Validation samples:", len(val_texts))

    print("\nBuilding vocabulary...")

    vocabulary = build_vocabulary(train_texts)

    print("Vocabulary size:", len(vocabulary))

    print("\nEncoding reviews...")

    train_data = ReviewDataset(
        train_texts,
        train_labels,
        vocabulary
    )

    val_data = ReviewDataset(
        val_texts,
        val_labels,
        vocabulary
    )

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = LSTMClassifier()

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    history = []

    print("\nStarting LSTM Experiment 2...")

    training_start = time.time()

    for epoch in range(EPOCHS):

        model.train()

        total_train_loss = 0

        for inputs, lengths, labels in train_loader:

            optimizer.zero_grad()

            outputs = model(inputs, lengths)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()

        train_loss = (
            total_train_loss / len(train_loader)
        )

        val_loss, _, _, _ = evaluate(
            model,
            val_loader,
            criterion
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "validation_loss": round(val_loss, 4)
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Train Loss: {train_loss:.4f} "
            f"| Validation Loss: {val_loss:.4f}"
        )

    training_time = time.time() - training_start

    print(
        f"\nTotal training time: {training_time:.2f} seconds"
    )

    print("\nFinal validation evaluation...")

    val_loss, predictions, actual_labels, prediction_time = (
        evaluate(model, val_loader, criterion)
    )

    metrics = {
        "experiment": "LSTM Experiment 2",
        "model": "PyTorch LSTM with Packed Sequences",
        "training_samples": len(train_texts),
        "validation_samples": len(val_texts),
        "epochs": EPOCHS,
        "vocabulary_size": len(vocabulary),
        "max_length": MAX_LENGTH,
        "training_time_seconds": round(training_time, 2),
        "prediction_time_seconds": round(prediction_time, 2),
        "validation_loss": round(val_loss, 4),
        "accuracy": round(
            accuracy_score(actual_labels, predictions), 4
        ),
        "precision": round(
            precision_score(actual_labels, predictions), 4
        ),
        "recall": round(
            recall_score(actual_labels, predictions), 4
        ),
        "f1_score": round(
            f1_score(actual_labels, predictions), 4
        ),
        "history": history
    }

    print("\n" + "=" * 55)
    print("LSTM EXPERIMENT 2 RESULTS")
    print("=" * 55)

    for key, value in metrics.items():
        if key != "history":
            print(f"{key}: {value}")

    print("\nClassification Report:")

    print(
        classification_report(
            actual_labels,
            predictions,
            target_names=["Negative", "Positive"]
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        actual_labels,
        predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"]
    )

    display.plot(values_format="d")
    plt.title("ReviewMind - LSTM Experiment 2")
    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "lstm_experiment2_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Loss curve
    plt.figure()

    plt.plot(
        [x["epoch"] for x in history],
        [x["train_loss"] for x in history],
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        [x["epoch"] for x in history],
        [x["validation_loss"] for x in history],
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("LSTM Experiment 2 - Learning Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / "lstm_experiment2_loss_curve.png",
        dpi=300
    )

    plt.close()

    # Save model and vocabulary
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocabulary": vocabulary,
            "config": {
                "vocab_size": VOCAB_SIZE,
                "max_length": MAX_LENGTH,
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM
            }
        },
        MODEL_PATH / "lstm_experiment2_model.pt"
    )

    with open(
        RESULT_PATH / "lstm_experiment2_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nExperiment 2 artifacts saved.")
    print("\nLSTM EXPERIMENT 2 COMPLETED!")


if __name__ == "__main__":
    train()
