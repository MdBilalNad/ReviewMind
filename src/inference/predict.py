
import joblib

MODEL_PATH = "models/saved/baseline_model.joblib"

print("Loading ReviewMind model...")
model = joblib.load(MODEL_PATH)

print("\nREVIEWMIND SENTIMENT ANALYZER")
print("Type 'exit' to quit.\n")

while True:
    review = input("Enter movie review: ")

    if review.lower() == "exit":
        print("Goodbye!")
        break

    if not review.strip():
        print("Please enter a review.")
        continue

    prediction = model.predict([review])[0]
    probability = model.predict_proba([review])[0]

    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = max(probability) * 100

    print(f"\nSentiment: {sentiment}")
    print(f"Confidence: {confidence:.2f}%")
    print("-" * 40)
