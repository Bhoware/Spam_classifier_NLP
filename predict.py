"""Interactive CLI to classify SMS messages as SPAM or HAM."""

from pathlib import Path
import sys

import joblib

from train import preprocess_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


def load_artifacts():
    """Load the trained classifier and TF-IDF vectorizer from disk."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        print(
            "Error: Saved model files not found. Please run 'python train.py' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_message(message: str, model, vectorizer) -> tuple[str, float]:
    """Preprocess a message and return (label, confidence_percent)."""
    cleaned = preprocess_text(message)
    features = vectorizer.transform([cleaned])
    prediction = int(model.predict(features)[0])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = float(probabilities[prediction]) * 100.0
    else:
        confidence = 100.0

    label = "SPAM" if prediction == 1 else "HAM"
    return label, confidence


def main() -> None:
    """Run the interactive prediction loop."""
    model, vectorizer = load_artifacts()
    print("SMS Spam Classifier ready! Type a message to classify, or 'exit' to quit.")

    while True:
        try:
            user_input = input("\nEnter a message: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            print("Please enter a non-empty message (or type 'exit' to quit).")
            continue

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        label, confidence = predict_message(user_input, model, vectorizer)
        print(f"Prediction: {label} (Confidence: {confidence:.2f}%)")


if __name__ == "__main__":
    main()
