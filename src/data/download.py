from datasets import load_dataset


def download_dataset():
    print("Downloading IMDB dataset...")

    dataset = load_dataset("stanfordnlp/imdb")

    print(dataset)
    print("\nTraining samples:", len(dataset["train"]))
    print("Testing samples:", len(dataset["test"]))

    dataset.save_to_disk("data/raw/imdb")

    print("\nDataset downloaded successfully!")

if __name__ == "__main__":
    download_dataset()