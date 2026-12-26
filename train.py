"""Train and evaluate SMS spam classification models using NLP and TF-IDF."""

from pathlib import Path
import re
import urllib.request
import zipfile
import io

import joblib
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.png"

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
)

_STEMMER = PorterStemmer()
_STOP_WORDS = None


def ensure_nltk_resources() -> None:
    """Download required NLTK resources if they are not already present."""
    resources = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
    }
    for name, resource_path in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(name, quiet=True)


def _get_stopwords() -> set[str]:
    """Load and cache the English stopwords set."""
    global _STOP_WORDS
    if _STOP_WORDS is None:
        ensure_nltk_resources()
        _STOP_WORDS = set(stopwords.words("english"))
    return _STOP_WORDS


def preprocess_text(text: str) -> str:
    """Clean, tokenize, remove stopwords, and stem a single text message."""
    if not isinstance(text, str):
        text = str(text)

    # Lowercase and keep only alphabetic characters and whitespace
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", text.lower())

    stop_words = _get_stopwords()
    tokens = word_tokenize(cleaned)
    processed_tokens = [
        _STEMMER.stem(token)
        for token in tokens
        if token.isalpha() and token not in stop_words
    ]
    return " ".join(processed_tokens)


def create_fallback_dataset(csv_path: Path) -> pd.DataFrame:
    """Generate a fallback 40-row dataset (20 spam, 20 ham) if download fails."""
    spam_messages = [
        "WINNER!! You have been selected to receive a $1000 Walmart gift card. Click now to claim!",
        "URGENT! Your mobile number has won $5000 cash prize. Reply CLAIM to 80055 now.",
        "Congratulations! You won a free iPhone 15. Visit http://bit.ly/claim-free to verify.",
        "FREE entry in 2 a weekly comp to win FA Cup final tkts. Text WIN to 87121.",
        "You are pre-approved for a $10,000 instant loan with 0% interest! Apply today.",
        "HOT SINGLES in your area want to chat! Reply YES to connect now.",
        "Claim your free vacation to Bahamas! Only 3 spots left. Call 09061701461 now!",
        "Your bank account is temporarily suspended. Verify your password immediately at secure-login.com.",
        "Earn $500 per day working from home! No experience needed. Start right now!",
        "SIX chances to win CASH! From 100 to 20,000 pounds txt CSH11 and send to 87575.",
        "Limited time offer: Get 80% off luxury watches today only! Shop now.",
        "FreeMsg: Why haven't you replied to my text? I'm waiting for you at club. Call 08712300220.",
        "You have 1 new voicemail from an unknown admirer. Dial *88 to listen now, costs $1.50/min.",
        "Act fast! Guaranteed weight loss pills, lose 15 pounds in 7 days. Order today.",
        "Win a brand new car! Text DRIVE to 60606. Standard msg rates apply.",
        "Important security alert: Unusual sign-in detected. Click link to confirm your card details.",
        "Get unlimited free ringtones and wallpapers! Text TONE to 84488 now.",
        "Exclusive VIP casino bonus: Deposit $10 and get $200 FREE! Play now!",
        "Your parcel could not be delivered. Pay $2.99 redelivery fee at track-parcel-now.net.",
        "FINAL NOTICE: You owe back taxes. Call immediately to avoid legal action.",
    ]
    ham_messages = [
        "Hey, are we still meeting for coffee at 4 pm today?",
        "Can you pick up some milk and bread on your way home?",
        "I'll be 10 minutes late, stuck in traffic near the bridge.",
        "Happy birthday! Hope you have an amazing day ahead.",
        "Did you finish reading the chapter for tomorrow's lecture?",
        "Sure, let's catch up after the team standup meeting.",
        "Mom called and asked if we are coming over for dinner on Sunday.",
        "Please send me the updated project report whenever you get a chance.",
        "Thanks for helping me move the boxes yesterday, really appreciate it!",
        "What time does the movie start tonight? Should I book tickets?",
        "I just got home safely. Talk to you tomorrow morning.",
        "Remember to bring your umbrella, the forecast says it might rain.",
        "Let me know once you reach the station so I can come pick you up.",
        "The meeting has been moved to Room 302 at 2:30 PM.",
        "Can you review my pull request when you have a few minutes?",
        "Haha that was hilarious! Let's do that again next weekend.",
        "I left my charger at your place, can I grab it tomorrow?",
        "Just checking in to see how your interview went today.",
        "Lunch was great! Thanks again for treating me.",
        "I am going to the gym now, will call you back around 7.",
    ]

    rows = [("spam", msg) for msg in spam_messages] + [("ham", msg) for msg in ham_messages]
    df = pd.DataFrame(rows, columns=["label", "message"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def download_or_load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load data/spam.csv, or download the SMS Spam Collection dataset (with fallback)."""
    if csv_path.exists():
        return pd.read_csv(csv_path)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    print("Dataset not found locally. Downloading SMS Spam Collection dataset...")
    try:
        with urllib.request.urlopen(DATASET_URL, timeout=15) as response:
            zip_bytes = response.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            with zf.open("SMSSpamCollection") as raw_file:
                df = pd.read_csv(
                    raw_file,
                    sep="\t",
                    header=None,
                    names=["label", "message"],
                    encoding="utf-8",
                )
        df.to_csv(csv_path, index=False)
        print(f"Downloaded {len(df)} messages to {csv_path}.")
        return df
    except Exception as exc:
        print(f"Download failed ({exc}). Generating 40-message fallback dataset...")
        df = create_fallback_dataset(csv_path)
        print(f"Saved fallback dataset ({len(df)} messages) to {csv_path}.")
        return df


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Evaluate a trained classifier and print metrics and classification report."""
    y_pred = model.predict(X_test)
    metrics = {
        "name": name,
        "model": model,
        "y_pred": y_pred,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    print(f"\n=== {name} ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1 Score : {metrics['f1']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"], digits=4))
    return metrics


def save_confusion_matrix(y_test, y_pred, model_name: str, output_path: Path) -> None:
    """Plot and save the confusion matrix heatmap for the best model."""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Ham (0)", "Spam (1)"],
        yticklabels=["Ham (0)", "Spam (1)"],
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def train() -> None:
    """Run the end-to-end training, evaluation, and model export pipeline."""
    ensure_nltk_resources()

    df = download_or_load_dataset(DATA_PATH)
    df = df.dropna(subset=["label", "message"]).copy()
    df["label_num"] = df["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label_num"])
    df["label_num"] = df["label_num"].astype(int)

    print(
        f"Loaded {len(df)} messages "
        f"(Ham: {(df['label_num'] == 0).sum()}, Spam: {(df['label_num'] == 1).sum()})."
    )

    print("Preprocessing messages...")
    df["cleaned_message"] = df["message"].apply(preprocess_text)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["cleaned_message"],
        df["label_num"],
        test_size=0.2,
        stratify=df["label_num"],
        random_state=42,
    )

    vectorizer = TfidfVectorizer(max_features=3000)
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)

    models = [
        ("Multinomial Naive Bayes", MultinomialNB()),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
    ]

    results = []
    for name, clf in models:
        clf.fit(X_train, y_train)
        results.append(evaluate_model(name, clf, X_test, y_test))

    best = max(results, key=lambda r: (r["f1"], r["accuracy"]))
    print(
        f"Best Model: {best['name']} "
        f"(F1={best['f1']:.4f}, Accuracy={best['accuracy']:.4f})"
    )

    save_confusion_matrix(y_test, best["y_pred"], best["name"], CONFUSION_MATRIX_PATH)
    print(f"Saved confusion matrix to {CONFUSION_MATRIX_PATH}")

    joblib.dump(best["model"], MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Saved best model to {MODEL_PATH} and vectorizer to {VECTORIZER_PATH}")


if __name__ == "__main__":
    train()
