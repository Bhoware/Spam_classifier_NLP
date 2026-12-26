# SMS Spam Classifier (NLP in Python)

A beginner-friendly, lightweight Natural Language Processing (NLP) project that classifies SMS messages as **Spam** or **Ham** (legitimate messages) using NLTK, TF-IDF vectorization, and scikit-learn.

---

## 1. Problem Statement

Unwanted SMS spam—such as phishing links, fake prize notifications, and fraudulent loan offers—clutters inboxes and poses security risks to users. The goal of this project is to build a simple, fast, and accurate text classification pipeline that automatically distinguishes spam messages from legitimate (`ham`) messages using classical NLP and machine learning techniques.

---

## 2. Dataset Description

This project uses the **UCI SMS Spam Collection** dataset (`data/spam.csv`), which contains labeled English SMS messages:

- **Total messages:** 5,572
- **Ham (legitimate):** 4,825 (~86.6%)
- **Spam:** 747 (~13.4%)
- **Columns:**
  - `label`: `"ham"` or `"spam"` (encoded as `0` for `ham`, `1` for `spam` during training)
  - `message`: raw SMS text

If `data/spam.csv` is missing and no internet connection is available, `train.py` automatically generates a 40-message fallback CSV (20 spam, 20 ham) so the pipeline still runs offline.

---

## 3. Tech Stack & Libraries

- **Python:** 3.9+ (tested on Python 3.13)
- **NLP:** `nltk` (tokenization, stopwords, Porter Stemmer)
- **Machine Learning & Features:** `scikit-learn` (`TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`, metrics)
- **Data Handling:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn` (confusion matrix plot)
- **Model Persistence:** `joblib`

---

## 4. Project Structure

```text
spam-classifier/
├── data/
│   └── spam.csv            # SMS Spam Collection dataset (label, message)
├── train.py                # Preprocessing, training, evaluation, and model saving
├── predict.py              # Interactive CLI for classifying custom messages
├── requirements.txt        # Python dependencies
├── .gitignore              # Ignores venv/, __pycache__/, and *.pkl
└── README.md               # Project documentation
```

Running `train.py` also generates `model.pkl`, `vectorizer.pkl`, and `confusion_matrix.png`.

---

## 5. NLP Pipeline Explained Step by Step

1. **Text Cleaning:** Convert text to lowercase and strip punctuation, symbols, and numbers using a regular expression (`re.sub(r"[^a-zA-Z\s]", " ", text.lower())`).
2. **Tokenization:** Split cleaned text into individual words using NLTK's `word_tokenize`.
3. **Stopword Removal:** Remove common English words (e.g., `"the"`, `"is"`, `"at"`) using `nltk.corpus.stopwords` so the model focuses on informative words.
4. **Stemming:** Reduce words to their root forms using `PorterStemmer` (e.g., `"winning"` → `"win"`, `"claimed"` → `"claim"`).
5. **TF-IDF Feature Extraction:** Convert preprocessed text into numerical feature vectors with `TfidfVectorizer(max_features=3000)`, weighting words by how informative they are across the corpus.
6. **Classification Model:** Train and compare **Multinomial Naive Bayes** and **Logistic Regression** on an 80/20 stratified train-test split (`random_state=42`), saving the top-performing model (`model.pkl`) and fitted vectorizer (`vectorizer.pkl`) with `joblib`.

---

## 6. Setup

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell / Command Prompt):**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

*(If activation causes trouble, call the virtual environment's Python directly: `venv\Scripts\python` on Windows or `venv/bin/python` on Mac/Linux.)*

### 2. Upgrade `pip` and Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download NLTK Resources

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

*(Note: `train.py` also auto-downloads these resources if they are missing.)*

---

## 7. How to Run

### Windows (PowerShell / CMD)

```powershell
cd spam-classifier
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
python predict.py
```

**No-activation alternative (Windows):**

```powershell
venv\Scripts\python.exe train.py
venv\Scripts\python.exe predict.py
```

### Mac / Linux

```bash
cd spam-classifier
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
python3 train.py
python3 predict.py
```

*(Note: `train.py` preprocesses the dataset, trains both models, saves `confusion_matrix.png`, and exports `model.pkl` and `vectorizer.pkl`. In `predict.py`, type any message at the prompt or `exit` to quit.)*

---

## 8. Results

Evaluated on the 20% stratified test split (**1,115 messages**: 966 Ham, 149 Spam):

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1 Score (Spam) |
| :--- | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** *(Best)* | **0.9758** | 0.9919 | **0.8255** | **0.9011** |
| **Logistic Regression** | 0.9722 | **1.0000** | 0.7919 | 0.8839 |

**Multinomial Naive Bayes** achieved the highest F1 score (**0.9011**) and accuracy (**97.58%**), so it was saved as `model.pkl` along with `confusion_matrix.png`.

---

## 9. Example Predictions

Actual output from running `python predict.py` with 3 sample messages (2 spam, 1 ham):

```text
SMS Spam Classifier ready! Type a message to classify, or 'exit' to quit.

Enter a message: Congratulations! You won a $1000 gift card. Click http://bit.ly/claim-prize to claim now!
Prediction: SPAM (Confidence: 93.83%)

Enter a message: URGENT! Your mobile number has won a free cash prize of 5000 pounds. Reply CLAIM to 87121 now.
Prediction: SPAM (Confidence: 99.21%)

Enter a message: Hey, are we still meeting for coffee at 4 pm today? Let me know!
Prediction: HAM (Confidence: 99.31%)

Enter a message: exit
Goodbye!
```

---

## 10. Future Improvements

- **N-grams:** Add word bigrams (`ngram_range=(1, 2)`) in `TfidfVectorizer` to capture multi-word spam phrases like `"free entry"` or `"claim prize"`.
- **Lemmatization:** Use `WordNetLemmatizer` instead of `PorterStemmer` for cleaner, dictionary-valid root words.
- **Class Imbalance & Threshold Tuning:** Tune decision thresholds or `class_weight` to improve spam recall without sacrificing precision.
- **Extra Features:** Include metadata such as message length, uppercase character ratio, URL presence, and digit count.
- **Cross-Validation:** Use k-fold cross-validation and hyperparameter tuning (`GridSearchCV`) for `alpha` in Naive Bayes and `C` in Logistic Regression.

---

## 11. Conclusion

This project demonstrates a complete, end-to-end NLP classification workflow in under 10 files and runs in just a few seconds. With classic text preprocessing (cleaning, tokenization, stopword removal, stemming) and TF-IDF features, a lightweight **Multinomial Naive Bayes** classifier achieves **97.58% accuracy** and **0.9011 F1 score** on the SMS Spam Collection dataset while remaining simple to inspect, train, and run from the command line.
