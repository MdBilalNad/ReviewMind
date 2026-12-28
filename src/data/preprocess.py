
import html
import re
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk
from sklearn.model_selection import train_test_split

RAW_PATH = "data/raw/imdb"
OUTPUT_PATH = Path("data/processed/imdb")

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20


def clean_text(text):
    """Clean HTML tags and normalize review text."""

    text = html.unescape(text)
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def prepare_dataset():
    print("Loading IMDB dataset...")

    dataset = load_from_disk(RAW_PATH)

    train_df = dataset["train"].to_pandas()
    test_df = dataset["test"].to_pandas()

    print("\n--- Initial Dataset Inspection ---")
    print("Training samples:", len(train_df))
    print("Testing samples:", len(test_df))

    print("\nMissing values:")
    print(train_df.isnull().sum())

    print("\nDuplicate training reviews:", train_df["text"].duplicated().sum())
    print("Duplicate testing reviews:", test_df["text"].duplicated().sum())

    # Remove rows with missing values.
    train_df = train_df.dropna(subset=["text", "label"]).copy()
    test_df = test_df.dropna(subset=["text", "label"]).copy()

    # Preserve original text and create cleaned text.
    for df in [train_df, test_df]:
        df["clean_text"] = df["text"].apply(clean_text)
        df["label"] = df["label"].astype(int)

    # Check for empty reviews after cleaning.
    train_df = train_df[train_df["clean_text"].str.len() > 0]
    test_df = test_df[test_df["clean_text"].str.len() > 0]

    # Split training data into train and validation.
    train_part, val_part = train_test_split(
        train_df,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=train_df["label"]
    )

    def to_hf_dataset(df):
        return Dataset.from_pandas(
            df[["clean_text", "label"]].reset_index(drop=True),
            preserve_index=False
        )

    processed = DatasetDict({
        "train": to_hf_dataset(train_part),
        "validation": to_hf_dataset(val_part),
        "test": to_hf_dataset(test_df)
    })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    processed.save_to_disk(str(OUTPUT_PATH))

    print("\n--- Processed Dataset Summary ---")

    for split in processed:
        labels = processed[split]["label"]

        print(f"\n{split.upper()}")
        print("Samples:", len(processed[split]))
        print("Negative:", labels.count(0))
        print("Positive:", labels.count(1))

    print("\nExample cleaned review:")
    print(processed["train"][0]["clean_text"][:300])

    print("\nDataset preparation completed!")
    print("Saved at:", OUTPUT_PATH)


if __name__ == "__main__":
    prepare_dataset()
