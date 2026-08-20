# Content Moderation Text Classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1RqsQ80HOLKNvyF3tv03z0TM8pNlOcGJx#scrollTo=c8fa8281)

A small, explainable text classifier that scores a piece of text against six content-moderation categories:
**toxic, severe toxic, obscene, threat, insult, identity-based hate.**

Built as a portfolio project to accompany a Master of Computer Science (AI & Data Science) application, and
grounded in hands-on content moderation work reviewing and labeling content at scale.

## Why this project

Two years of trust & safety and content annotation work raised a question worth answering with an actual model
instead of just an opinion: how far can a lightweight, fully-explainable classifier get on this task, and where
does it predictably fail? This project is that experiment, done properly (real dataset, real evaluation metrics,
honest limitations) rather than a toy demo.

## Approach

- **Dataset:** [Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
  (Conversation AI, Jigsaw & Google), ~160,000 Wikipedia talk-page comments, human-labeled across six categories.
  This is a **multi-label** problem, a comment can be positive for more than one category at once.
- **Features:** TF-IDF over word uni+bigrams (30,000 features).
- **Model:** one Logistic Regression classifier per label (One-vs-Rest), with `class_weight="balanced"` to handle
  heavy label imbalance (90% of comments have none of the six labels; `threat` and `identity_hate` each cover
  under 1% of the data).
- **Why classical ML over a transformer:** speed, cost, and most importantly, auditability. Every prediction
  traces back to specific words and their learned weights, no black box to explain away. For a moderation tool,
  being able to say *why* something was flagged matters as much as the flag itself.

![Label distribution](label_distribution.png)

## Results (held-out 20% test set)

| Category       | Precision | Recall | F1    | ROC-AUC |
|----------------|-----------|--------|-------|---------|
| toxic          | 0.646     | 0.856  | 0.737 | 0.970   |
| severe_toxic   | 0.297     | 0.776  | 0.430 | 0.980   |
| obscene        | 0.702     | 0.875  | 0.779 | 0.982   |
| threat         | 0.226     | 0.649  | 0.336 | 0.987   |
| insult         | 0.569     | 0.841  | 0.679 | 0.975   |
| identity_hate  | 0.290     | 0.704  | 0.411 | 0.966   |

ROC-AUC is strong across the board (0.97-0.99), the model separates positive from negative cases well.
Precision at the default 0.5 threshold is noticeably lower on the rarest categories (`threat`, `identity_hate`,
`severe_toxic`): with so few positive examples, the balanced class weighting trades precision for recall, the
model would rather over-flag than miss a rare case. In a real deployment this is exactly what per-category
threshold tuning is for (see Next Steps).

![Precision, recall, F1 by category](metrics_by_label.png)

## Interpretability

Because the model is linear over TF-IDF features, the top-weighted words per category can be read directly off
the trained coefficients, no separate explainability tooling needed. For example, `threat` is driven by words
like *kill, die, rape, death, destroy*; `toxic`/`obscene` are dominated by profanity. This doubles as a bias
audit tool: it's a quick way to check whether a category is keying off slurs and threats (expected) versus
neutral identity terms (a known failure mode for this class of model, see Limitations).

## Limitations

- **"Harassment" isn't a clean label here.** The dataset scores individual comments, not repeated or targeted
  behavior across a conversation. Real harassment is often a *pattern* across multiple messages, which a
  single-comment classifier structurally can't see.
- **Known bias risk around identity terms.** Toxicity classifiers trained on data like this tend to associate
  neutral mentions of identity terms (naming a religion, nationality, orientation, etc.) with toxicity, because
  those terms co-occur with abuse more often in the training data. `identity_hate` and `toxic` scores deserve
  extra scrutiny on text that mentions an identity group without attacking it.
- **English-only, Wikipedia-register text.** Performance will degrade on social media slang, non-English text,
  code-switching, and sarcasm.
- **No conversational context.** Each comment is scored alone; quoted text and sarcasm are common sources of
  false positives and negatives for any comment-level moderation model.
- **0.5 threshold is a default, not a recommendation.** A real system would tune thresholds per category against
  the actual cost of false positives vs. false negatives, with a human-in-the-loop review step.

## Next steps

- Compare against a fine-tuned small transformer (DistilBERT) to see how much the linear model gives up in
  exchange for its interpretability.
- Tune per-label thresholds off precision-recall curves instead of a flat 0.5.
- Build a held-out set of neutral sentences that mention identity terms, specifically to measure the bias risk
  noted above rather than just asserting it.

## Files

- `content_moderation_model.ipynb`, full notebook: data loading, EDA, preprocessing, training, evaluation,
  interpretability, and an `evaluate_text()` inference function, executed end to end with results included.
- `models/`, saved TF-IDF vectorizer and six trained classifiers (`joblib`), plus `eval_results.csv`.
- `data/`, dataset (auto-downloaded by the notebook if not already present).

## Reproducing

```
pip install pandas scikit-learn matplotlib joblib jupyter
jupyter notebook content_moderation_model.ipynb
```
The notebook downloads the dataset itself on first run if `data/train.csv` isn't already there.
