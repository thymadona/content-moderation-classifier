import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ---------------------------------------------------------------
md("""# Content Moderation Text Classifier

A small, explainable text classification model that scores a piece of text against six content-moderation
categories: **toxic, severe toxic, obscene, threat, insult, identity-based hate**.

**Approach:** classical ML (TF-IDF features + one Logistic Regression classifier per category), trained on the
Jigsaw Toxic Comment Classification dataset (~160k Wikipedia talk-page comments, human-labeled by Jigsaw/Google's
Conversation AI team, the same team behind the Perspective API).

**Why classical ML instead of a transformer:** this project is meant to be fast to train, cheap to run, and easy
to explain end to end, including *why* the model flags a given piece of text (see the "Interpretability" section).
That auditability matters a lot for a moderation tool, arguably more than squeezing out a few extra points of
accuracy with a black-box deep learning model.

**Scope note:** this is a portfolio / learning project, not a production moderation system. The "Limitations"
section at the end is deliberately blunt about where this falls short of real-world use.
""")

# ---------------------------------------------------------------
code("""import re
import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve, average_precision_score
)
import joblib

RANDOM_STATE = 42
DATA_DIR = pathlib.Path("data")
MODEL_DIR = pathlib.Path("models")
MODEL_DIR.mkdir(exist_ok=True)

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
""")

# ---------------------------------------------------------------
md("""## 1. Data

Source: Jigsaw Toxic Comment Classification Challenge (Kaggle / Conversation AI, Jigsaw & Google).
Each row is a Wikipedia talk-page comment, labeled by human raters across six overlapping categories
(a comment can be positive for more than one label at once, this is a **multi-label** problem, not multi-class).

The cell below downloads the dataset if it isn't already sitting in `data/train.csv`, so this notebook is
reproducible on its own.""")

code("""csv_path = DATA_DIR / "train.csv"

if not csv_path.exists():
    import urllib.request
    DATA_DIR.mkdir(exist_ok=True)
    url = "https://raw.githubusercontent.com/iampukar/toxic-comments-classification/master/train.csv"
    urllib.request.urlretrieve(url, csv_path)

df = pd.read_csv(csv_path)
print(df.shape)
df.head(3)
""")

# ---------------------------------------------------------------
md("""## 2. Label distribution

Content moderation datasets are almost always heavily imbalanced, most comments are clean. That matters a lot for
how we train and evaluate: plain accuracy would be meaningless here (predicting "not toxic" for everything would
already score ~90%+ accuracy), so we'll lean on precision/recall/F1/ROC-AUC per label instead.""")

code("""label_counts = df[LABELS].sum().sort_values(ascending=False)
label_rate = (label_counts / len(df) * 100).round(2)

summary = pd.DataFrame({"positive_count": label_counts, "positive_rate_%": label_rate})
print(summary)

fig, ax = plt.subplots(figsize=(7, 4))
label_rate.plot(kind="bar", ax=ax, color="#4C72B0")
ax.set_ylabel("% of comments positive for label")
ax.set_title("Label prevalence (Jigsaw Toxic Comment dataset)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("label_distribution.png", dpi=120)
plt.show()

print(f"\\n{(df[LABELS].sum(axis=1) == 0).mean() * 100:.1f}% of comments have none of the six labels.")
""")

# ---------------------------------------------------------------
md("""## 3. Text cleaning

Light-touch cleaning only. Wikipedia talk-page comments carry some boilerplate (IP addresses, timestamps,
newlines from signatures) that adds noise without adding signal for toxicity detection, so we strip that out.
We deliberately do **not** remove punctuation like `!` and `?` or aggressively strip case, both carry real signal
for this task (e.g. ALL CAPS and repeated punctuation correlate with toxic comments).""")

code("""def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"\\n", " ", text)                          # newlines
    text = re.sub(r"\\d{1,3}(?:\\.\\d{1,3}){3}", " ", text)      # IP addresses
    text = re.sub(r"http\\S+|www\\.\\S+", " ", text)             # URLs
    text = re.sub(r"\\s+", " ", text).strip()
    return text

df["clean_text"] = df["comment_text"].apply(clean_text)
df[["comment_text", "clean_text"]].sample(3, random_state=RANDOM_STATE)
""")

# ---------------------------------------------------------------
md("""## 4. Train / test split

One split shared across all six labels, so results are comparable label-to-label.""")

code("""X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["clean_text"], df[LABELS],
    test_size=0.2, random_state=RANDOM_STATE
)
print(f"train: {len(X_train_text):,} rows | test: {len(X_test_text):,} rows")
""")

# ---------------------------------------------------------------
md("""## 5. Features: TF-IDF

Word-level TF-IDF with uni+bigrams. Bigrams matter here, phrases like "shut up" or "kill yourself" carry
meaning single tokens don't. Capped vocabulary size keeps the model small and fast.""")

code("""vectorizer = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    stop_words="english",
    sublinear_tf=True,
)

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)
print("TF-IDF matrix:", X_train.shape)
""")

# ---------------------------------------------------------------
md("""## 6. Model: one Logistic Regression classifier per label (One-vs-Rest)

Each of the six categories gets its own binary classifier sharing the same TF-IDF features. `class_weight="balanced"`
compensates for the label imbalance shown above, without it, the rare classes (`threat`, `severe_toxic`) would
mostly get ignored.""")

code("""models = {}

for label in LABELS:
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=4.0, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train[label])
    models[label] = clf
    print(f"trained: {label}")
""")

# ---------------------------------------------------------------
md("""## 7. Evaluation

Per-label precision, recall, F1 (at the default 0.5 threshold) plus ROC-AUC and average precision
(threshold-independent, better for judging a model meant to output a *score*, not just a hard yes/no).""")

code("""rows = []
for label in LABELS:
    proba = models[label].predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    rows.append({
        "label": label,
        "precision": precision_score(y_test[label], pred, zero_division=0),
        "recall": recall_score(y_test[label], pred, zero_division=0),
        "f1": f1_score(y_test[label], pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test[label], proba),
        "avg_precision": average_precision_score(y_test[label], proba),
    })

results = pd.DataFrame(rows).set_index("label").round(3)
results
""")

code("""fig, ax = plt.subplots(figsize=(7, 4))
results[["precision", "recall", "f1"]].plot(kind="bar", ax=ax)
ax.set_ylim(0, 1)
ax.set_title("Precision / Recall / F1 by category (threshold = 0.5)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("metrics_by_label.png", dpi=120)
plt.show()
""")

# ---------------------------------------------------------------
md("""## 8. Interpretability: what words drive each label

Because these are linear models over TF-IDF features, every prediction is directly traceable to specific words
and phrases, no hidden layers to explain away. This is the main practical payoff of choosing classical ML
for this project: for a moderation tool, being able to say *why* something was flagged is often as important
as the flag itself.""")

code("""feature_names = np.array(vectorizer.get_feature_names_out())

def top_terms(label, n=12):
    coefs = models[label].coef_[0]
    top_idx = np.argsort(coefs)[-n:][::-1]
    return list(zip(feature_names[top_idx], coefs[top_idx].round(2)))

for label in LABELS:
    terms = ", ".join(f"{t}({w})" for t, w in top_terms(label, 8))
    print(f"{label:15s} -> {terms}")
""")

# ---------------------------------------------------------------
md("""## 9. Inference: evaluate a new piece of text

`evaluate_text()` takes a raw string and returns a probability per category, this is the "product" surface of
the project: given text only, score it against all six criteria.

The demo examples below are deliberately mild (no slurs or real threats), the model was trained on the labeled
dataset above, which does contain genuinely toxic language; the examples here just exercise the pipeline safely.""")

code("""def evaluate_text(text: str, threshold: float = 0.5) -> dict:
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    scores = {label: float(models[label].predict_proba(vec)[0, 1]) for label in LABELS}
    flagged = [label for label, p in scores.items() if p >= threshold]
    return {"text": text, "scores": {k: round(v, 3) for k, v in scores.items()}, "flagged": flagged}


demo_texts = [
    "I really enjoyed this movie, the acting was great!",
    "You are an idiot and everyone here thinks so too.",
    "Get out of here or you'll regret it, I'm warning you.",
    "Thanks for the helpful explanation, that cleared it up.",
]

for t in demo_texts:
    result = evaluate_text(t)
    print(json.dumps(result, indent=2))
    print("-" * 60)
""")

# ---------------------------------------------------------------
md("""## 10. Limitations & ethical considerations

Being explicit about these is part of the point of the project, a moderation model that's deployed without this
kind of scrutiny is how false positives and biased enforcement happen in practice.

- **"Harassment" isn't a clean label here.** The dataset scores individual comments, not repeated or targeted
  behavior across a conversation. `insult`, `threat`, and `identity_hate` are reasonable proxies, but real
  harassment is often a *pattern* across multiple messages, which a single-comment classifier can't see.
- **Known bias risk: identity terms.** This dataset (and toxicity classifiers trained on similar data generally)
  have a documented tendency to associate neutral mentions of identity terms (e.g. naming a religion, nationality,
  or sexual orientation) with toxicity, because those terms co-occur with abuse more often in the training data.
  That means `identity_hate` and `toxic` scores deserve extra scrutiny on text that simply *mentions* an identity
  group without attacking it. Section 8's word list is one way to audit for this.
- **English-only, Wikipedia-register text.** Trained on Wikipedia talk-page comments, performance will degrade on
  other domains (social media slang, non-English text, code-switching, sarcasm).
- **No context window.** Each comment is scored alone. Quoted text, sarcasm, and in-jokes are frequent sources of
  false positives/negatives for any comment-level moderation model, this one included.
- **Threshold = 0.5 is a default, not a recommendation.** In a real system, thresholds per category would be tuned
  against the actual cost of false positives vs false negatives for that platform, and probably reviewed with a
  human-in-the-loop step rather than auto-actioned.

## 11. Next steps

- Compare against a fine-tuned small transformer (e.g. DistilBERT) to see how much the linear model gives up.
- Try per-label threshold tuning off the precision-recall curves instead of a flat 0.5.
- Evaluate false-positive rate specifically on a held-out set of neutral sentences that mention identity terms,
  to directly measure the bias risk noted above.
""")

# ---------------------------------------------------------------
md("## 12. Save the model artifacts")

code("""joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
for label, clf in models.items():
    joblib.dump(clf, MODEL_DIR / f"model_{label}.joblib")

results.to_csv(MODEL_DIR / "eval_results.csv")
print("saved vectorizer + 6 models +", "eval_results.csv", "to", MODEL_DIR)
""")

nb["cells"] = cells
nbf.write(nb, "content_moderation_model.ipynb")
print("notebook written")
