from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="ReviewMind API")

MODEL_PATH = Path("models/saved/baseline_model.joblib")
model = joblib.load(MODEL_PATH)


class ReviewRequest(BaseModel):
    review: str


@app.get("/")
def home():
    return {"message": "ReviewMind API is running!"}


@app.post("/predict")
def predict(request: ReviewRequest):
    review = request.review.strip()

    if not review:
        raise HTTPException(status_code=400, detail="Review cannot be empty.")

    prediction = int(model.predict([review])[0])
    probabilities = model.predict_proba([review])[0]

    return {
        "sentiment": "Positive" if prediction == 1 else "Negative",
        "confidence": round(float(max(probabilities)) * 100, 2)
    }