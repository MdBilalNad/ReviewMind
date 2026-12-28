# ReviewMind 🎬
### Movie Review Sentiment Analysis & Model Benchmarking

ReviewMind is an NLP-based sentiment analysis project that classifies movie reviews as Positive or Negative. It explores traditional machine learning and deep learning approaches, compares model performance, and provides real-time predictions through a REST API.

The project uses the Stanford IMDb Large Movie Review Dataset and includes data preprocessing, model training, evaluation, inference, and API testing.

## 🚀 Features

- Movie review sentiment classification
- Text preprocessing and cleaning
- TF-IDF feature extraction
- Logistic Regression baseline
- PyTorch LSTM experiment
- Model performance benchmarking
- Accuracy, precision, recall, and F1-score evaluation
- Confusion matrix visualization
- Interactive command-line prediction
- FastAPI REST API
- Automated API testing using Pytest

## 🧠 Models Implemented

### 1. TF-IDF + Logistic Regression

A traditional machine learning baseline using TF-IDF features with unigram and bigram representations.

Configuration:
- Maximum vocabulary features: 100,000
- N-gram range: (1, 2)
- Minimum document frequency: 2
- Classifier: Logistic Regression
- Training samples: 20,000

### 2. LSTM (PyTorch)

A recurrent neural network experiment designed to learn sequential information from movie reviews.

Configuration:
- Vocabulary size: 15,000
- Maximum sequence length: 150
- Embedding dimension: 64
- Hidden dimension: 64
- Batch size: 128
- Training samples: 8,000
- Epochs: 3

The initial LSTM experiment was completed successfully. A subsequent packed-sequence experiment was attempted but interrupted because of CPU training time.

## 📊 Model Comparison

Validation results:

| Model | Training Samples | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 20,000 | 89.96% | 89.49% | 90.56% | 90.02% |
| LSTM Experiment 1 | 8,000 | 53.96% | 54.96% | 43.84% | 48.78% |

**Observation:** Logistic Regression outperformed the initial LSTM experiment. The models used different training sample sizes, so this is not a perfectly controlled comparison.

## 🏆 Final Test Evaluation

The Logistic Regression model was evaluated on the untouched official IMDb test dataset containing 25,000 reviews.

| Metric | Result |
|---|---:|
| Accuracy | 89.45% |
| Precision | 89.01% |
| Recall | 90.02% |
| F1 Score | 89.51% |
| Prediction Time | 16.36 seconds |
| Test Samples | 25,000 |

The model achieved balanced classification performance across positive and negative sentiment classes.

The official test set was kept separate from model training and validation.

## 📁 Project Structure

```text
ReviewMind/
│
├── api/
│   └── main.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── saved/
│   └── checkpoints/
│
├── reports/
│   ├── figures/
│   └── results/
│
├── src/
│   ├── data/
│   │   └── preprocess.py
│   │
│   ├── evaluation/
│   │   └── compare_models.py
│   │
│   ├── features/
│   │
│   ├── inference/
│   │   └── predict.py
│   │
│   └── training/
│       ├── train_baseline.py
│       └── train_lstm.py
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
├── config.yaml
├── .gitignore
└── README.md
```

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas & NumPy | Data processing |
| Scikit-learn | TF-IDF and Logistic Regression |
| PyTorch | LSTM implementation |
| Hugging Face Datasets | Dataset loading |
| FastAPI | REST API development |
| Uvicorn | API server |
| Pytest | Automated testing |
| Matplotlib | Result visualization |
| Joblib | Model serialization |

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/MdBilalNad/ReviewMind.git
cd ReviewMind
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

**Note:** The repository excludes raw and processed dataset files. Download and prepare the IMDb dataset using the preprocessing pipeline before running training or evaluation scripts. The trained model artifact must also be available locally for inference and API usage.

## ▶️ Running the Project

### Interactive Prediction

```bash
python src/inference/predict.py
```

Example:

```text
REVIEWMIND SENTIMENT ANALYZER

Enter movie review:
This movie was absolutely fantastic!

Sentiment: Positive
Confidence: 75.12%
```

### Start the FastAPI Server

```bash
uvicorn api.main:app --reload
```

The API will run at:

http://127.0.0.1:8000

### API Documentation

Open:

http://127.0.0.1:8000/docs

## 🔌 API Usage

**Endpoint:** `POST /predict`

Request:

```json
{
  "review": "This movie was absolutely fantastic. I loved it!"
}
```

Example response:

```json
{
  "sentiment": "Positive",
  "confidence": 86.28
}
```

The API returns:
- Sentiment classification: Positive or Negative
- Confidence: Maximum predicted class probability expressed as a percentage.

Note: The confidence value is not a calibrated probability of correctness.

## 🧪 Automated Testing

ReviewMind includes automated tests for its FastAPI backend.

Run:

```bash
python -m pytest tests/test_api.py -v
```

Test coverage:

| Test | Status |
|---|---|
| API health check | Passed |
| Positive review prediction | Passed |
| Negative review prediction | Passed |
| Empty review validation | Passed |

**Current result: 4/4 tests passed.**

## 📈 Key Learnings

- Implementing an end-to-end NLP workflow.
- Preparing and splitting real-world text datasets.
- Building traditional machine learning and deep learning models.
- Evaluating models using multiple classification metrics.
- Comparing model performance and computational efficiency.
- Deploying trained models through REST APIs.
- Writing automated tests for machine learning applications.
- Working with CPU-based model training and inference constraints.

## 🔮 Future Improvements

- Improve LSTM architecture and training performance.
- Conduct controlled experiments using equal training sample sizes.
- Explore transformer-based sentiment classification.
- Add ROC-AUC and precision-recall curves.
- Add API deployment and monitoring.
- Improve prediction confidence calibration.
- Add a web-based user interface.

## 👨‍💻 Author

**Bilal**

B.Tech Computer Science Engineering | AI & Cloud Computing

GitHub: [MdBilalNad](https://github.com/MdBilalNad)

Project Repository: [ReviewMind](https://github.com/MdBilalNad/ReviewMind)

---

*ReviewMind — Exploring NLP, Machine Learning, Deep Learning, and Model Evaluation.*